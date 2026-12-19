"""Regression test for OpeningService._commit_edge local MVCC compare collapsing.

On the integrate lane, OpeningService._commit_edge emitted 3 compares per local
services row (MOD + VALUE + VERSION), exceeding etcd's max_txn_ops=100 cap on
B=3 founding blocks (103 ops -> REFUSED_LIMIT, deadlocking GENESIS -> TRAINING).
Collapsing redundant VALUE/VERSION compares on local rows already pinned by
positive MOD == mod_revision via pin_local_versions(tx, reads) preserves full
MVCC equivalence while fitting B=3 under the 100-op cap.
"""
from __future__ import annotations

import inspect

import mesh.control.services.opening as opening_mod
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import Cmp, Row
from mesh.runtime.native_training_reads import pin_local_versions


def test_opening_commit_edge_calls_pin_local_versions() -> None:
    src = inspect.getsource(opening_mod.OpeningService._commit_edge)
    assert "pin_local_versions(tx, reads)" in src


def test_pin_local_versions_keeps_three_block_opening_under_txn_cap() -> None:
    """Simulate a 3-block founding opening transaction (48 local pinned rows via
    tx.row() + 6 writes + 2 external/absence compares = 104 ops > cap 100) and
    verify pin_local_versions brings it cleanly under 100 while preserving every
    MOD == mod_revision and external/absence guard."""
    part = S.Partition("a" * 32, "services")
    tx = T.Txn(part)
    reads_map: dict[str, Row] = {}
    for i in range(48):
        suffix = f"row-{i}"
        key = part.key(suffix)
        row = Row(key=key, value=f"v{i}".encode(), create_revision=1, mod_revision=10 + i, version=1, lease=0)
        reads_map[key] = row
        tx.row(suffix, row)
    for i in range(6):
        tx.put(f"out-{i}", b"payload")
    # External/absence guards must never be dropped.
    tx.compares.append(Cmp("/mesh/other/lease", "LEASE", "EQUAL", 999))
    tx.compares.append(Cmp(part.key("absent-replay"), "CREATE", "EQUAL", 0))

    raw_ops = len(tx.compares) + len(tx.success)
    assert raw_ops > 100, f"expected raw opening to exceed 100 ops, got {raw_ops}"

    reads = T.Reads(part, 100, reads_map)
    pin_local_versions(tx, reads)
    tx.compares = list(dict.fromkeys(tx.compares))
    collapsed_ops = len(tx.compares) + len(tx.success)
    assert collapsed_ops <= 100, f"expected collapsed ops <= 100, got {collapsed_ops}"
    # Every local row must retain its positive MOD == mod_revision guard,
    # and every external/absence guard must remain untouched.
    mod_keys = {c.key for c in tx.compares if c.target == "MOD" and c.result == "EQUAL"}
    for i in range(48):
        assert part.key(f"row-{i}") in mod_keys
    assert Cmp("/mesh/other/lease", "LEASE", "EQUAL", 999) in tx.compares
    assert Cmp(part.key("absent-replay"), "CREATE", "EQUAL", 0) in tx.compares
