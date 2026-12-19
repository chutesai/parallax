"""Failing-first test for Syncer Fix #2: linearizable chunked EtcdControlStore.get_many (>100 keys)."""
from __future__ import annotations

import base64
import os
import unittest
from unittest.mock import patch

from mesh.control.client import EtcdControlStore, StoreError


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


class _FakeChunkedStore(EtcdControlStore):
    """Simulates etcd's real 128-op/txn limit on /v3/kv/txn."""

    def __init__(self, data: dict[str, bytes], rev: int = 42, max_ops: int = 128):
        self._data = dict(data)
        self._rev = rev
        self._max_ops = max_ops
        self.calls: list[tuple[int, int | None]] = []

    def _post(self, path: str, body: dict, *, mutating: bool = False, **kwargs):
        assert path == "/v3/kv/txn" and not mutating
        ops = body.get("success") or []
        if len(ops) > self._max_ops:
            raise StoreError("etcdserver: too many operations in txn request", code=3)
        pinned_rev = None
        responses = []
        for op in ops:
            rr = op["request_range"]
            if "revision" in rr:
                pinned_rev = int(rr["revision"])
            key = base64.b64decode(rr["key"]).decode()
            if key in self._data:
                responses.append({
                    "response_range": {
                        "count": "1",
                        "kvs": [{
                            "key": _b64(key),
                            "value": base64.b64encode(self._data[key]).decode(),
                            "mod_revision": str(self._rev),
                            "create_revision": "1",
                            "version": "1",
                            "lease": "0",
                        }],
                    }
                })
            else:
                responses.append({"response_range": {"count": "0", "kvs": []}})
        self.calls.append((len(ops), pinned_rev))
        return {"header": {"revision": str(self._rev)}, "responses": responses}


class TestScaleChunkedGetMany(unittest.TestCase):
    def test_get_many_over_128_keys_fails_without_chunking_and_succeeds_pinned_with_chunking(self):
        keys = [f"k/{i:04d}" for i in range(250)]
        data = {k: f"val-{k}".encode() for k in keys[::2]}

        # Kill switch OFF -> reproduces exact etcd >128 ops/txn crash (hit at N=31 in AdmissionQueue)
        store_off = _FakeChunkedStore(data, rev=77, max_ops=128)
        with patch.dict(os.environ, {"MESH_SCALE_CHUNKED_GET_MANY": "0"}):
            with self.assertRaises(StoreError):
                store_off.get_many(keys)

        # Enabled -> splits into <=100-key chunks all pinned to the exact same MVCC revision=77
        store_on = _FakeChunkedStore(data, rev=77, max_ops=128)
        with patch.dict(os.environ, {"MESH_SCALE_CHUNKED_GET_MANY": "1"}):
            rows, rev = store_on.get_many(keys)
        self.assertEqual(rev, 77)
        self.assertEqual(len(rows), 250)
        self.assertEqual(rows["k/0000"].value, b"val-k/0000")
        self.assertIsNone(rows["k/0001"])
        self.assertEqual(rows["k/0248"].value, b"val-k/0248")
        # Chunk 0 establishes rev=77 (pinned_rev=None); chunks 1 and 2 pin revision=77
        self.assertEqual(store_on.calls, [(100, None), (100, 77), (50, 77)])


if __name__ == "__main__":
    unittest.main()
