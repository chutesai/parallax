"""A separate attacker process for tests/control/test_statement_witness.py.

It holds what someone with the control store's host holds: the store's client address and rows it recorded
earlier. It holds NO operator key, no validator key and no root key. usage:
    _attacker_b.py <endpoint> <rows.cbor>     writes every recorded (key, value) row back into the store
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mesh.control.client import EtcdControlStore, Put  # noqa: E402
from mesh.wire import cbor  # noqa: E402

store = EtcdControlStore([sys.argv[1]], timeout=5.0)
rows = cbor.decode(Path(sys.argv[2]).read_bytes())
assert store.txn([], [Put(r["k"], r["v"]) for r in rows]).succeeded
print("attacker wrote", len(rows), "rows")
