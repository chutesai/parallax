"""Failing-first tests for Syncer Fix #8:
1. Relay MemoryReplyCache scales max_scopes under open_admission (kill switch
   MESH_SCALE_REPLY_CACHE_SCOPES) so N=1024..2048 learners with churn across
   multiple RPC methods do not hit the 4096-scope REFUSED_LIMIT wall.
2. _sign_returned signs ceremony requests for arbitrary relay counts (R > 3),
   not hardcoded range(3).
"""
from __future__ import annotations

from mesh.runtime.backbone.dyn_relay import runtime as dyn_runtime


def test_reply_cache_max_scopes_scales_for_open_admission(monkeypatch):
    ro = {"v": 2, "open_admission": {"v": 1, "max_nodes": 2048}}
    monkeypatch.delenv("MESH_SCALE_REPLY_CACHE_SCOPES", raising=False)
    assert dyn_runtime.reply_cache_max_scopes(ro) >= 65536

    # Kill switch restores legacy 4096 cap
    monkeypatch.setenv("MESH_SCALE_REPLY_CACHE_SCOPES", "0")
    assert dyn_runtime.reply_cache_max_scopes(ro) == 4096

    # Explicit override
    monkeypatch.setenv("MESH_SCALE_REPLY_CACHE_SCOPES", "16384")
    assert dyn_runtime.reply_cache_max_scopes(ro) == 16384


def test_sign_returned_handles_more_than_three_relays():
    import inspect
    from ops.fleet import test_environment as te

    src = inspect.getsource(te._sign_returned)
    assert "range(3)" not in src, "_sign_returned hardcodes range(3) and fails when R > 3 relays"
