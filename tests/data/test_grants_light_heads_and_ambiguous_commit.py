"""Failing-first regression tests for DataAuthority._auth under light_heads and AmbiguousCommit handling."""
from __future__ import annotations

import pytest

from mesh.control.client import AmbiguousCommit
from mesh.control import txn as T
from mesh.data import grants as G
from mesh.wire.status import DynStatus as D


def test_grants_module_imports_ambiguous_commit():
    """grants._commit_multi_txn_batch catches AmbiguousCommit at module scope (no NameError)."""
    assert hasattr(G, "AmbiguousCommit") and G.AmbiguousCommit is AmbiguousCommit


def test_grants_auth_light_heads_no_stale_is_founding_or_reserved():
    """DataAuthority._auth under light_heads works without removed OA.is_founding_or_reserved."""
    class _FakeReads:
        def __init__(self, rows: dict[str, object] | None = None):
            self._rows = rows or {}

        def get(self, k: str):
            return self._rows.get(k)

        def decoded(self, k: str, schema):
            return None

    class _FakeTx:
        def __init__(self):
            self.absent_keys: list[str] = []

        def absent(self, k: str):
            self.absent_keys.append(k)
            return self

    da = object.__new__(G.DataAuthority)
    da.ro = {
        "open_admission": {"enabled": True, "max_nodes": 1000},
        "native_initialization": {
            "owners": [{"participant_id": "owner-0"}],
        },
    }
    da.native_execution = object()
    tx = _FakeTx()
    reads = _FakeReads()

    # Dynamic non-founding member under light_heads must authenticate via fence check without AttributeError.
    res = da._auth(tx, reads, "dyn-learner-1", 1)
    assert res["participant_id"] == "dyn-learner-1"
    assert res["incarnation"] == 1
    assert res["status"] == "live"
    assert tx.absent_keys == ["fence/dyn-learner-1/1"]


def test_grants_commit_multi_handles_ambiguous_commit():
    """_commit_multi resolves AmbiguousCommit instead of raising NameError."""
    class _FakeStore:
        def get_many(self, keys):
            return {}, 1

        def txn(self, compares, success):
            raise AmbiguousCommit("simulated etcd timeout")

    da = object.__new__(G.DataAuthority)
    da.ro = {"limits": {"cas_retry_min_ms": 1, "cas_retry_max_ms": 2}}
    da.store = _FakeStore()
    da.p = G.S.Partition("a" * 32, "grants", "0")
    da.leader = object()
    da.native_execution = None
    da.last_op_count = 0
    da.last_request_bytes = 0
    da.transactions = 0

    class _FakeGuard:
        suffix = "leader"

        def guard(self, tx):
            return tx

    out = da._commit_multi(
        [],
        lambda r: T.Txn(da.p),
        guard=_FakeGuard(),
    )
    assert out.status == D.UNKNOWN_COMMIT


def test_g_issue_inlines_range_under_light_heads_when_tier_off():
    """g.issue must include inline range when light_heads is enabled even with learner_tier OFF."""
    import inspect
    from mesh.runtime.backbone.dyn_handlers import g as g_mod

    src = inspect.getsource(g_mod)
    assert "tier_on or _OA.light_heads_enabled" in src
