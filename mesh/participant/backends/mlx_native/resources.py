"""Continuous full-smoke accounting; host sampling never imports MLX."""
import json
import os
import re
import signal
import struct
import subprocess
import threading
import time
from contextlib import contextmanager

from mesh.runtime.fleet_formats.tensors import require


def host_memory():
    text = subprocess.check_output(['vm_stat'], text=True, timeout=5)
    page = int(re.search(r'page size of (\d+) bytes', text).group(1))
    # vm_stat/vm_stat.c prints raw free_count - speculative_count as "Pages
    # free", so add its separately printed speculative pages exactly once.
    available = page*sum(int(re.search(r'^'+re.escape(name)+r':\s+(\d+)', text, re.M).group(1))
                        for name in ('Pages free', 'Pages inactive', 'Pages speculative'))
    # SDK sys/sysctl.h: xsw_usage is three uint64 followed by two uint32.
    raw = subprocess.check_output(['sysctl', '-bn', 'vm.swapusage'], timeout=5)
    require(len(raw) == 32, 'native swap accounting layout differs')
    return available, struct.unpack('=QQQII', raw)[2]


def abort_owned_smoke(reason):
    print(json.dumps(dict(event='resource-refusal', reason=reason)), flush=True)
    # Exact self PID, from this module file. The attached launcher waits/reaps.
    os.kill(os.getpid(), signal.SIGTERM)


class SmokeResources:
    def __init__(self, policy, *, sample=host_memory, abort=abort_owned_smoke, interval=.25,
                 allow_cache=False, configure_wired=False):
        self.policy, self.sample, self.abort, self.interval = policy, sample, abort, interval
        self.allow_cache = bool(allow_cache)
        self.configure_wired = bool(configure_wired)
        if not self.allow_cache:
            require(policy.cache_cap_gib == 0, 'full-smoke peak accounting requires disabled cache')
        self.admission_available, self.initial_swap = sample()
        self.budget = policy.allocation_budget(available_bytes=self.admission_available)
        self.minimum_available, self.swap_growth, self.peak_used = self.admission_available, 0, 0
        self.cache_bound_gib = policy.cache_cap_gib
        self.phase_peaks = []
        self.started = time.monotonic()
        self.failure, self.device, self.phase = None, None, 'runtime-import'
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.thread = threading.Thread(target=self._watch, name='sw05-memory-watch')

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def attach_device(self, mx):
        self.sample_now()
        with self.lock:
            # Memory limits are MLX evaluation guidelines. The independent
            # peak/host watchdog below rejects crossings, even inside restore.
            available, swapped = self.sample()
            self.minimum_available = min(self.minimum_available, available)
            self.swap_growth = max(self.swap_growth, swapped-self.initial_swap)
            self.budget = min(self.budget, available-self.policy.reserve_gib*2**30)
            require(self.budget > 0, 'no native allocation budget after runtime import')
            mx.set_cache_limit(self.policy.cache_cap_gib*2**30)
            mx.clear_cache()
            mx.set_memory_limit(self.budget)
            if self.configure_wired:
                mx.set_wired_limit(min(self.budget, mx.device_info()['max_recommended_working_set_size']))
            self.device = mx
            self._check_device()

    def _check_device(self):
        if self.device is None:
            return
        active = self.device.get_active_memory()
        cached = self.device.get_cache_memory()
        peak = self.device.get_peak_memory()
        self.peak_used = max(self.peak_used, active+cached, peak)
        # get_peak_memory records active allocations, not a historical sum of
        # active+cache. Charge the entire configured cache against that peak,
        # retaining a conservative history check alongside the sampled sum.
        charged_peak = peak + self.cache_bound_gib*2**30
        require(active+cached <= self.budget and charged_peak <= self.budget,
                'smoke device allocation budget exceeded')
        self.policy.guard(active_bytes=active, cached_bytes=cached, peak_bytes=charged_peak,
            available_bytes=self.minimum_available, swap_growth_bytes=self.swap_growth,
            elapsed_seconds=time.monotonic()-self.started)

    def _cache_phase(self, gib):
        with self.lock:
            require(self.device is not None and type(gib) is int and 0 <= gib <= self.policy.cache_cap_gib,
                    'cache phase exceeds configured policy')
            self._check_device()
            self.phase_peaks.append(dict(active_peak=self.device.get_peak_memory(),
                cache_bound_gib=self.cache_bound_gib, aggregate_peak=self.peak_used))
            self.device.set_cache_limit(gib*2**30)
            self.device.clear_cache()
            # History has been checked under the previous cache bound and
            # retained in peak_used before the phase counter is reset.
            self.device.reset_peak_memory()
            self.cache_bound_gib = gib
            self._check_device()

    @contextmanager
    def cache_phase(self, gib):
        previous = self.cache_bound_gib
        self._cache_phase(gib)
        try:
            yield
        finally:
            self._cache_phase(previous)

    def sample_now(self):
        available, swapped = self.sample()
        with self.lock:
            self.minimum_available = min(self.minimum_available, available)
            self.swap_growth = max(self.swap_growth, swapped-self.initial_swap)
            self.policy.guard(active_bytes=0, available_bytes=available, swap_growth_bytes=self.swap_growth,
                              elapsed_seconds=time.monotonic()-self.started)
            self._check_device()

    def guard(self, phase):
        with self.lock:
            self.phase = phase
            require(self.failure is None, self.failure or 'resource watcher failed')
            require(time.monotonic()-self.started < self.policy.max_seconds, 'smoke deadline exceeded')
            self._check_device()

    def _watch(self):
        while not self.stop.is_set():
            try:
                self.sample_now()
            except Exception as exc:
                with self.lock:
                    self.failure = (f'{self.phase}: {exc}; budget={self.budget}, peak_used={self.peak_used}, '
                                    f'available_min={self.minimum_available}, swap_growth={self.swap_growth}')
                self.stop.set()
                self.abort(self.failure)
                return
            self.stop.wait(self.interval)
