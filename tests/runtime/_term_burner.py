"""A compromised relay burning lease terms on the control store's term rows (its own process).

It holds what every relay holds: store credentials. It claims the rows of the given fragments
again and again under two relay ids in turn, which the row rule answers with a strictly higher
term each time. argv: <store endpoints> <run_id> <fragments> <seconds>. Prints one JSON line.
"""
from __future__ import annotations

import json
import os
import sys
import time


def main(argv: list[str]) -> int:
    from mesh.control.client import EtcdControlStore
    from mesh.runtime import trunk_seats as TS
    from mesh.wire import ids

    store = EtcdControlStore([e for e in argv[0].split(",") if e], timeout=5.0)
    run_id, fragments, seconds = argv[1], [int(x) for x in argv[2].split(",")], float(argv[3])
    mine = [ids.peer_id(os.urandom(32)).hex() for _ in range(2)]
    burned, refused, last = 0, 0, 0
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        try:
            last = TS.claim_terms(store, run_id, fragments, holder_id=666, relay_id=mine[burned % 2])
            burned += 1
        except Exception:  # noqa: BLE001
            refused += 1
    took = time.monotonic() - start
    print(json.dumps({"burned": burned, "refused": refused, "last_term": last, "seconds": round(took, 3),
                      "per_second": round(burned / took, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
