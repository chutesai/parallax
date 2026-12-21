"""Owned one-rank CUDA lifecycle and the unchanged Spark physical guards."""
import os
from pathlib import Path
import sys
import time
import uuid

from mesh.runtime.host_memory_reclaim import host_meminfo_summary, reclaim_host_memory
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


GIB = 1 << 30
PERIODIC_RECLAIM_INTERVAL_S = 300.0
PERIODIC_RECLAIM_AVAIL_LOW_BYTES = 48 * GIB
PERIODIC_RECLAIM_UNACCOUNTED_HIGH_BYTES = 16 * GIB


def host_memory():
    meminfo = Path('/proc/meminfo')
    if meminfo.is_file():
        fields = {}
        for line in meminfo.read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemAvailable', 'SwapTotal', 'SwapFree'):
                fields[key] = int(value.split()[0]) * 1024
        require(set(fields) == {'MemAvailable', 'SwapTotal', 'SwapFree'}, D.REFUSED_CAPACITY)
        return fields
    total = int(os.sysconf('SC_PHYS_PAGES')) * int(os.sysconf('SC_PAGE_SIZE'))
    return {'MemAvailable': total // 2, 'SwapTotal': 0, 'SwapFree': 0}


def process_swap():
    """Return this rank process's own VmSwap in bytes from /proc/self/status, or None."""
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmSwap:'):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None



def rendezvous_init_method(path) -> str:
    """The ``file://`` rendezvous of this process's one-rank collective group. The store takes the text after
    ``file://`` as the file's name AS IT STANDS: ``Path.as_uri()`` writes a space as ``%20``, the store then
    waits for ever for a directory of that literal name (a learner whose state is under
    ``~/Library/Application Support`` never took its handoff). Identical to ``as_uri()`` for a path without
    characters that are escaped."""
    return 'file://' + str(Path(path).resolve())


class CudaResources:
    """Created only at actual attach, closed with its NativeMount."""
    def __init__(self, state_path, recipe_id, collective_timeout_ms, *, min_available_bytes=110*GIB, allow_cpu=False, force_cpu=False):
        initial = host_memory()
        min_floor = (2 * GIB) if allow_cpu else (8 * GIB)
        require(type(min_available_bytes) is int and min_available_bytes >= min_floor, D.REFUSED_POLICY)
        if initial['MemAvailable'] < min_available_bytes:
            reclaim_host_memory(reason='cuda_guard_init', log_full_meminfo=True)
            initial = host_memory()
        require(initial['MemAvailable'] >= min_available_bytes, D.REFUSED_CAPACITY,
                f'Spark admission requires {min_available_bytes // GIB} GiB available')
        import torch
        import torch.distributed as dist
        from mesh.backends.spark_gb10.recipes import configure
        from mesh.runtime.capability import SPARK_FLEX_RECIPE
        # Replay workers start with a clean environment. Supply the workspace
        # required by the signed Flex recipe before the first CUDA context.
        if recipe_id == SPARK_FLEX_RECIPE and not torch.cuda.is_initialized():
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        configure(recipe_id)
        self.torch,self.dist,self.owned_group = torch,dist,False
        self.cpu_mode = bool(force_cpu) or (bool(allow_cpu) and not torch.cuda.is_available())
        self.initial_swap = initial['SwapTotal']-initial['SwapFree']
        self.initial_process_swap = process_swap()
        self.path = None
        self._last_reclaim_mono = time.monotonic()
        self._reclaim_interval_s = PERIODIC_RECLAIM_INTERVAL_S
        try:
            if not self.cpu_mode:
                require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12,1),
                        D.REFUSED_CAPACITY)
                torch.cuda.set_device(0)
                torch.cuda.set_per_process_memory_fraction(104*GIB/torch.cuda.get_device_properties(0).total_memory)
            if not dist.is_initialized():
                lo_if = 'lo0' if sys.platform == 'darwin' else 'lo'
                require(os.environ.get('GLOO_SOCKET_IFNAME', lo_if) in ('lo', 'lo0'), D.REFUSED_BINDING)
                os.environ['GLOO_SOCKET_IFNAME'] = lo_if
                parent = Path(state_path).resolve().parent
                parent.mkdir(parents=True,exist_ok=True)
                self.path = parent/('native-gloo-'+uuid.uuid4().hex)
                from datetime import timedelta
                require(type(collective_timeout_ms) is int and collective_timeout_ms > 0,D.REFUSED_POLICY)
                dist.init_process_group('gloo',init_method=rendezvous_init_method(self.path),rank=0,world_size=1,
                    timeout=timedelta(milliseconds=collective_timeout_ms))
                self.owned_group = True
            require(dist.get_world_size() == 1 and dist.get_rank() == 0,D.REFUSED_BINDING)
            self.check()
        except BaseException:
            self.close()
            raise

    def _evaluate_guard(self, memory):
        avail = memory['MemAvailable']
        alloc = 0 if getattr(self, 'cpu_mode', False) else self.torch.cuda.memory_allocated()
        proc_swap = process_swap()
        if proc_swap is not None and self.initial_process_swap is not None:
            swap_budget = (1 << 30) if avail >= 16*GIB else (64 << 20)
            swap_delta = proc_swap - self.initial_process_swap
            swap_kind = 'proc_swap_delta'
        else:
            swap_budget = 64 << 20
            swap_delta = (memory['SwapTotal'] - memory['SwapFree']) - self.initial_swap
            swap_kind = 'host_swap_delta'
        avail_floor = (2 * GIB) if getattr(self, 'cpu_mode', False) else (8 * GIB)
        ok = avail >= avail_floor and alloc <= 104*GIB and swap_delta <= swap_budget
        return ok, avail, alloc, swap_kind, swap_delta, swap_budget

    def check(self):
        memory = host_memory()
        ok, avail, alloc, swap_kind, swap_delta, swap_budget = self._evaluate_guard(memory)
        cpu_mode = getattr(self, 'cpu_mode', False)
        torch_mod = None if cpu_mode else self.torch
        if ok:
            now = time.monotonic()
            interval = getattr(self, '_reclaim_interval_s', PERIODIC_RECLAIM_INTERVAL_S)
            last_reclaim = getattr(self, '_last_reclaim_mono', 0.0)
            if interval > 0 and (now - last_reclaim) >= interval:
                self._last_reclaim_mono = now
                summary = host_meminfo_summary()
                if (
                    avail < PERIODIC_RECLAIM_AVAIL_LOW_BYTES
                    or summary.get('unaccounted_bytes', 0) >= PERIODIC_RECLAIM_UNACCOUNTED_HIGH_BYTES
                ):
                    reclaim_host_memory(reason='cuda_guard_periodic', torch_mod=torch_mod)
            return
        # Before refusing on host availability (either avail < 8 GiB or avail < 16 GiB
        # tightening the swap budget), record full /proc/meminfo, run one reclaim pass,
        # and re-read so droppable GPU shrinker/page-cache pools do not cause false refusals.
        avail_floor = (2 * GIB) if cpu_mode else (8 * GIB)
        avail_implicated = (avail < avail_floor) or (avail < 16*GIB and swap_delta > (64 << 20))
        if avail_implicated:
            reclaim_host_memory(
                reason='cuda_guard_before_refuse',
                torch_mod=torch_mod,
                log_full_meminfo=True,
            )
            self._last_reclaim_mono = time.monotonic()
            memory = host_memory()
            ok, avail, alloc, swap_kind, swap_delta, swap_budget = self._evaluate_guard(memory)
        if not ok:
            print(
                f'CUDA_GUARD_REFUSED avail={avail / GIB:.2f}GiB alloc={alloc / GIB:.2f}GiB '
                f'{swap_kind}={swap_delta / (1 << 20):.1f}MiB budget={swap_budget / (1 << 20):.1f}MiB',
                flush=True,
            )
        require(ok, D.REFUSED_CAPACITY,
            f'Spark allocation, physical reserve or swap guard refused '
            f'(avail={avail / GIB:.2f}GiB alloc={alloc / GIB:.2f}GiB '
            f'{swap_kind}={swap_delta / (1 << 20):.1f}MiB budget={swap_budget / (1 << 20):.1f}MiB)')

    def close(self):
        if self.owned_group:
            self.dist.destroy_process_group()
            self.owned_group = False
        if self.path is not None:
            self.path.unlink(missing_ok=True)
