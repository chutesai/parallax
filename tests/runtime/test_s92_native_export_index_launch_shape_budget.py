"""Failing-first test for launch-shape native_export_index relay cache thrashing.

At fine3_p20_e96_k10_f7168 with two class templates (spark-gb10-128 + m5max-128),
the immutable native export member index contains ~175,000 CID->size entries (~20 MiB).
With CACHE_SHARES['native_export_index'] == 0.01 (2.56 MiB at default 256 MiB budget),
every DynBlob.Get rebuilt and immediately evicted the index (0% hit rate, ~1.5s/blob).
"""
from __future__ import annotations

from mesh.control import cache_budget as CB


def test_native_export_index_holds_launch_shape_entry_at_default_budget(monkeypatch):
    monkeypatch.delenv("MESH_RELAY_CACHE_BUDGET_BYTES", raising=False)
    monkeypatch.delenv("MESH_RELAY_CACHE_BOUNDS", raising=False)

    # Simulate a launch-shape export index (~175,000 36-byte CID -> int entries).
    n_members = 175_000
    cid_prefix = b"\x01\x55\x12\x20" + b"\xab" * 28
    members = {cid_prefix + i.to_bytes(4, "big"): 524288 for i in range(n_members)}
    entry = {
        "root_cids": [cid_prefix + b"\xff\xff\xff\xfe", cid_prefix + b"\xff\xff\xff\xff"],
        "root_set": {cid_prefix + b"\xff\xff\xff\xfe", cid_prefix + b"\xff\xff\xff\xff"},
        "index_set": set(),
        "bucket_set": set(),
        "members": members,
        "found_origin": True,
        "found_trunk": False,
    }

    budget = CB.cache_budget_bytes("native_export_index")
    cache = CB.ByteBoundedOrderedDict("native_export_index", register=False)
    key = (b"inv-cid", b"run-bytes")
    cache[key] = entry
    cache.trim_to(budget)

    assert len(cache) == 1, (
        f"launch-shape native_export_index ({cache.bytes_used}B) evicted under default budget ({budget}B)"
    )
    assert cache.evictions == 0
