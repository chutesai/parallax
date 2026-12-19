"""OS-visible names for Mesh-owned Python threads (no global monkeypatch)."""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor as _Executor


def os_thread_name(name: str) -> bytes:
    raw = name.encode("ascii", "replace")
    # Keep long lane names distinguishable within Linux's 15-byte limit.
    return raw if len(raw) <= 15 else raw[:10] + b"-" + hashlib.blake2s(raw, digest_size=2).hexdigest().encode()


def set_thread_name(name: str | None = None) -> bool:
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(15, ctypes.c_char_p(os_thread_name(name or threading.current_thread().name)), 0, 0, 0) == 0
    except (AttributeError, OSError):
        return False


class Thread(threading.Thread):
    def __init__(self, *args, **kwargs):
        if not kwargs.get("name") and kwargs.get("target"):
            target = kwargs["target"]
            kwargs["name"] = getattr(target, "__module__", "mesh").split(".")[-1] + ":" + getattr(target, "__qualname__", "worker")
        super().__init__(*args, **kwargs)

    def run(self):
        set_thread_name()
        try:
            return super().run()
        finally:
            # Preserve short-lived worker CPU in an active profiling window.
            _note_thread_exit()


_worker_local = threading.local()


def _note_thread_exit():
    # During interpreter shutdown sys/module globals may already be gone.
    try:
        module = sys.modules.get("mesh.runtime.host_profile")
        if module is not None and module._ACTIVE is not None:
            module._ACTIVE.note_thread_exit()
    except Exception:
        pass


class _PoolExit:
    def __del__(self):
        # threading.local values are released in the exiting worker, while
        # its native TID can still be sampled. No executor-private APIs.
        _note_thread_exit()


def _initialize_worker(initializer, initargs):
    set_thread_name()
    _worker_local.exit_notifier = _PoolExit()
    if initializer is not None:
        initializer(*initargs)


class ThreadPoolExecutor(_Executor):
    def __init__(self, max_workers=None, thread_name_prefix="", initializer=None, initargs=()):
        prefix = thread_name_prefix or sys._getframe(1).f_globals.get("__name__", "mesh").split(".")[-1] + "-pool"
        super().__init__(max_workers, prefix,
                         initializer=_initialize_worker, initargs=(initializer, initargs))


async def with_named_default_executor(awaitable, *, thread_name_prefix):
    """Run on a dedicated asyncio.run loop, which owns executor shutdown."""
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(thread_name_prefix=thread_name_prefix))
    return await awaitable


# stdlib HTTP server request workers also need a name inside the worker.
from http.server import ThreadingHTTPServer as _HTTPServer


class ThreadingHTTPServer(_HTTPServer):
    def process_request_thread(self, request, client_address):
        set_thread_name("mesh-http")
        try:
            return super().process_request_thread(request, client_address)
        finally:
            _note_thread_exit()
