"""M5 full-replica admission and safe-point guards (R-MLXADMIT).

No framework/device import occurs until the admitted native host explicitly
constructs this guard. Host memory is observed from the kernel, never supplied
by a capability report or caller-controlled environment variable.
"""
import ctypes
import os
import re
import subprocess
import sys

from mesh.runtime.fleet_formats.tensors import require


GIB = 1 << 30
ADMISSION_BYTES = 100 * GIB
DEVICE_CAP_BYTES = 96 * GIB
HOST_RESERVE_BYTES = 8 * GIB
CACHE_RELEASE_MARGIN_BYTES = 4 * GIB

_ORIG_CHECK_OUTPUT = subprocess.check_output
_HOST_VM_INFO64 = 4
_LIBSYSTEM = None


class _VMStatistics64(ctypes.Structure):
    _fields_ = [
        ('free_count', ctypes.c_uint32),
        ('active_count', ctypes.c_uint32),
        ('inactive_count', ctypes.c_uint32),
        ('wire_count', ctypes.c_uint32),
        ('zero_fill_count', ctypes.c_uint64),
        ('reactivations', ctypes.c_uint64),
        ('pageins', ctypes.c_uint64),
        ('pageouts', ctypes.c_uint64),
        ('faults', ctypes.c_uint64),
        ('cow_faults', ctypes.c_uint64),
        ('lookups', ctypes.c_uint64),
        ('hits', ctypes.c_uint64),
        ('purges', ctypes.c_uint64),
        ('purgeable_count', ctypes.c_uint32),
        ('speculative_count', ctypes.c_uint32),
        ('decompressions', ctypes.c_uint64),
        ('compressions', ctypes.c_uint64),
        ('swapins', ctypes.c_uint64),
        ('swapouts', ctypes.c_uint64),
        ('compressor_page_count', ctypes.c_uint32),
        ('throttled_count', ctypes.c_uint32),
        ('external_page_count', ctypes.c_uint32),
        ('internal_page_count', ctypes.c_uint32),
        ('total_uncompressed_pages_in_compressor', ctypes.c_uint64),
    ]


_HOST_VM_INFO64_COUNT = ctypes.sizeof(_VMStatistics64) // 4


def _darwin_available_bytes_inproc():
    global _LIBSYSTEM
    if _LIBSYSTEM is None:
        lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_statistics64.argtypes = [
            ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.host_statistics64.restype = ctypes.c_int
        _LIBSYSTEM = lib
    stats = _VMStatistics64()
    count = ctypes.c_uint32(_HOST_VM_INFO64_COUNT)
    kr = _LIBSYSTEM.host_statistics64(
        _LIBSYSTEM.mach_host_self(), _HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(count),
    )
    require(kr == 0, 'native host Mach VM accounting unavailable')
    page_size = int(os.sysconf('SC_PAGESIZE'))
    require(page_size > 0, 'native host page accounting unavailable')
    return page_size * (int(stats.free_count) + int(stats.inactive_count) + int(stats.speculative_count))


def available_bytes():
    if sys.platform == 'darwin' and subprocess.check_output is _ORIG_CHECK_OUTPUT:
        return _darwin_available_bytes_inproc()
    output = subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=5)
    page = re.search(r'page size of (\d+) bytes', output)
    require(page is not None, 'native host page accounting unavailable')
    values = [re.search(r'^' + re.escape(name) + r':\s+(\d+)\.', output, re.M)
              for name in ('Pages free', 'Pages inactive', 'Pages speculative')]
    require(all(value is not None for value in values), 'native host available accounting unavailable')
    return int(page.group(1)) * sum(int(value.group(1)) for value in values)


class NativeMemoryGuard:
    def __init__(self, *, min_available_bytes: int = ADMISSION_BYTES, sealed_for_class: str | None = None):
        require(type(min_available_bytes) is int and min_available_bytes >= HOST_RESERVE_BYTES,
                'M5 admission threshold must be at least the 8 GiB host reserve')
        if sealed_for_class is None:
            require(available_bytes() >= min_available_bytes,
                    f'M5 admission requires {min_available_bytes // GIB} GiB available')
        else:
            # The threshold is the run's sealed value for this class: the refusal names the class,
            # the sealed requirement and what this host measured.
            measured = available_bytes()
            require(measured >= min_available_bytes,
                    f'M5 admission refused for class {sealed_for_class}: the run seals '
                    f'open_admission.class_min_available_gib[{sealed_for_class}] = {min_available_bytes // GIB} GiB '
                    f'of available memory and this host has {measured / GIB:.1f} GiB available')
        from .mlx_native.native import preflight_environment
        preflight_environment()
        import mlx.core as mx
        # One native rank per process. Apply the device allocator limit BEFORE
        # constructing model, optimizer, transpose caches or restore candidates.
        mx.set_memory_limit(DEVICE_CAP_BYTES)
        self.mx = mx
        self.check()

    def relieve(self):
        """Give back what the device allocator keeps only for reuse, when the host is near the reserve.

        The allocator's cache is free buffers held to make the next allocation cheap (several GiB
        at the launch shape).  Far from the reserve it stays, because it is speed; within
        ``CACHE_RELEASE_MARGIN_BYTES`` of the reserve it is released before the reserve is
        checked.  The check below is unchanged and runs on what the host then reports."""
        if available_bytes() >= HOST_RESERVE_BYTES + CACHE_RELEASE_MARGIN_BYTES:
            return 0
        cached = int(self.mx.get_cache_memory())
        if cached <= 0:
            return 0
        self.mx.clear_cache()
        self.cache_releases = getattr(self, 'cache_releases', 0) + 1
        self.cache_released_bytes = getattr(self, 'cache_released_bytes', 0) + cached
        return cached

    def check(self):
        require(self.mx.get_active_memory() <= DEVICE_CAP_BYTES,
                'M5 device allocation exceeds the 96 GiB class cap')
        require(available_bytes() >= HOST_RESERVE_BYTES,
                'M5 physical host reserve is below 8 GiB')
