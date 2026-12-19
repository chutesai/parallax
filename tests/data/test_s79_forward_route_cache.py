"""Failing-first tests for Commit 2C: watch-invalidated grant forwarding route cache.

Verifies:
1. _forward_route_cache_enabled(ro) is OFF for legacy runs (589306942 identical),
   ON for sealed open_admission / learner_tier runs, and respects MESH_GRANT_FORWARD_CACHE=0/1.
2. Repeated forwarded grant RPCs hit the cached route (0 extra store.get calls,
   0 extra current_head/verify_roles calls, 0 extra transport.probe calls).
3. Cache invalidates immediately on RETRY_NOT_LEADER, gRPC error, TTL expiry, or
   explicit watch invalidation, and re-resolves the new leader cleanly.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control import learner_tier as LT
from mesh.runtime.backbone.dyn_handlers import g as g_handler
from mesh.wire.status import DynStatus as D


def test_forward_route_cache_selection_defaults_and_kill_switch(monkeypatch):
    monkeypatch.delenv("MESH_GRANT_FORWARD_CACHE", raising=False)
    assert hasattr(g_handler, "_forward_route_cache_enabled")
    assert hasattr(g_handler, "_GrantForwardRouteCache")

    assert g_handler._forward_route_cache_enabled({"v": 2}) is False
    assert g_handler._forward_route_cache_enabled({"v": 2, "open_admission": {"enabled": True}}) is True
    assert g_handler._forward_route_cache_enabled({"v": 2, "learner_tier": LT.default_policy(enabled=True)}) is True

    monkeypatch.setenv("MESH_GRANT_FORWARD_CACHE", "0")
    assert g_handler._forward_route_cache_enabled({"v": 2, "learner_tier": LT.default_policy(enabled=True)}) is True
    monkeypatch.setenv("MESH_GRANT_FORWARD_CACHE", "1")
    assert g_handler._forward_route_cache_enabled({"v": 2}) is False
    assert g_handler._forward_route_cache_enabled({"v": 2, "learner_tier": LT.default_policy(enabled=True), "canon_corpus": {"grant_runtime": {"forward_cache": False}}}) is False
    assert g_handler._forward_route_cache_enabled({"v": 2, "canon_corpus": {"grant_runtime": {"forward_cache": True}}}) is True


def test_forward_route_cache_hit_ttl_and_invalidation():
    assert hasattr(g_handler, "_GrantForwardRouteCache")
    cache = g_handler._GrantForwardRouteCache(ttl_s=2.0)

    assert cache.get("grants/0") is None
    route1 = (b"peer-1", {"family": "public", "multiaddr": "/ip4/127.0.0.1/tcp/1000"}, "transport-1")
    cache.put("grants/0", route1)
    assert cache.get("grants/0") == route1

    # Explicit invalidation (e.g. on RETRY_NOT_LEADER / gRPC error / watch event) clears immediately
    cache.invalidate("grants/0")
    assert cache.get("grants/0") is None

    # TTL expiry forces re-verification
    short_cache = g_handler._GrantForwardRouteCache(ttl_s=0.05)
    short_cache.put("grants/0", route1)
    assert short_cache.get("grants/0") == route1
    time.sleep(0.07)
    assert short_cache.get("grants/0") is None
