"""Failing-first tests for S82 Commit 4: single-flight grant forward route cache resolution,
preserving cached route on DEADLINE_EXCEEDED (invalidating only on UNAVAILABLE/leader change),
and LIFO backpressure in GrantGroupCommitter when backlog builds.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time

import grpc

from mesh.runtime.backbone.dyn_handlers import g as g_handler


def test_forward_route_cache_single_flight_prevents_thundering_herd():
    cache = g_handler._GrantForwardRouteCache(ttl_s=30.0)
    assert hasattr(cache, "get_or_resolve"), "_GrantForwardRouteCache must expose single-flight get_or_resolve()"

    resolve_calls = [0]
    lock = threading.Lock()

    def _slow_resolve():
        time.sleep(0.03)
        with lock:
            resolve_calls[0] += 1
        return (b"peer-leader", {"family": "public"}, "transport-leader")

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(cache.get_or_resolve, "grants/0", _slow_resolve) for _ in range(16)]
        results = [f.result() for f in futs]

    assert resolve_calls[0] == 1, f"expected 1 single-flight resolve across 16 callers, got {resolve_calls[0]}"
    assert all(r == (b"peer-leader", {"family": "public"}, "transport-leader") for r in results)


def test_forward_route_cache_should_not_invalidate_on_deadline_exceeded():
    assert hasattr(g_handler, "_should_invalidate_forward_cache_on_grpc_error")

    class _FakeRpcErr(grpc.RpcError):
        def __init__(self, code):
            self._code = code

        def code(self):
            return self._code

    # Transient server-side deadline expiry does NOT mean the leader died/moved!
    assert g_handler._should_invalidate_forward_cache_on_grpc_error(_FakeRpcErr(grpc.StatusCode.DEADLINE_EXCEEDED)) is False
    # Transport/endpoint failure MUST invalidate immediately so failover is instant!
    assert g_handler._should_invalidate_forward_cache_on_grpc_error(_FakeRpcErr(grpc.StatusCode.UNAVAILABLE)) is True
    assert g_handler._should_invalidate_forward_cache_on_grpc_error(_FakeRpcErr(grpc.StatusCode.INTERNAL)) is True
    assert g_handler._should_invalidate_forward_cache_on_grpc_error(_FakeRpcErr(grpc.StatusCode.UNKNOWN)) is True
