"""Several spot validator processes on one spool (`spot_validator --claim-ttl-s`).

A replay of a real learner's window takes as long as the window took the learner, so one validator process
keeps up with about one learner. Before this change two processes started on the same spool both replayed
every request and the second answer replaced the first (an unpublished measurement):
nothing let them share the work.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from mesh.guards.reference_queue import ReferenceSpool
from mesh.guards.spot_validator import REQUEST_KIND, SPOT_SUBDIR, serve_once


class _Slow:
    def __init__(self, name: str, served: list) -> None:
        self.name, self.served = name, served

    def serve(self, body):  # noqa: ANN001
        time.sleep(0.05)
        self.served.append((self.name, body["n"]))
        return {"ok": True, "by": self.name}


def test_each_request_is_replayed_by_exactly_one_of_the_workers_and_a_dead_workers_claim_is_taken_over(tmp_path: Path) -> None:
    spool = ReferenceSpool(tmp_path / "home-0" / SPOT_SUBDIR)
    for n in range(12):
        spool.submit(f"r{n:02d}", REQUEST_KIND, {"n": n})
    served: list = []

    def worker(name: str) -> None:
        v = _Slow(name, served)
        while serve_once(tmp_path, v, claim_ttl_s=3600.0, limit=1):
            pass

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads)
    assert sorted(n for _w, n in served) == list(range(12))              # every request once, none twice
    assert len({w for w, _n in served}) >= 2                             # and the workers did share them
    assert len(list(spool.take_results())) == 12
    assert not list((spool.root / "req").glob("*.claim"))

    # a claim left by a worker that died: not served while it is fresh, taken over once it is old
    spool.submit("late", REQUEST_KIND, {"n": 99})
    claim = spool.root / "req" / "late.claim"
    claim.write_text("0 0\n")
    assert serve_once(tmp_path, _Slow("w9", served), claim_ttl_s=3600.0) == 0
    os.utime(claim, (time.time() - 7200, time.time() - 7200))
    assert serve_once(tmp_path, _Slow("w9", served), claim_ttl_s=3600.0) == 1 and served[-1] == ("w9", 99)

    # one process without claims behaves as before: it serves what is pending and leaves no claim file
    spool.submit("plain", REQUEST_KIND, {"n": 100})
    assert serve_once(tmp_path, _Slow("w0", served)) == 1 and not list((spool.root / "req").glob("*.claim"))
