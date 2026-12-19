"""Hostile and broken mirrors for proofs of the distribution tier (DIST_TIER.md). NOT part of the
product: a proof starts one of these as a process of its own in place of an honest mirror.

    python -m mesh.participant.backends.synthetic.dist_faults mirror --fault garbage|stall|lag ...
        (the other arguments are the honest mirror's: mesh/runtime/trunk_syncer/dist.py)

``garbage``: accepts pushes like an honest mirror (so records name it as a holder) and answers every
             request for a blob with the right status, the right length and random bytes.
``stall``:   accepts pushes; a request for a blob gets no answer until the reader gives up.
``slow``:    an honest mirror on a thin link: the answer begins at once and the body follows at about
             100 kB a second.
``lag``:     loses every push after the first ``--lag-keep`` (answers them with an error and stores
             nothing) and never pulls: a mirror that fell behind and stays behind.
"""
from __future__ import annotations

import argparse
import os
import time

from mesh.runtime.trunk_syncer import dist

FAULTS = ("garbage", "stall", "lag", "slow")


def handler_class(fault: str, *, lag_keep: int = 0, stall_s: float = 3600.0) -> type:
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")

    class HostileHandler(dist.MirrorHandler):
        def send_blob(self, name: str) -> None:
            st = self.state
            if fault == "lag":
                if not st.store.has(name):
                    st.count("misses")
                    return self._answer(404)             # and never pulls
                return super().send_blob(name)
            size = st.store.size(name)
            if size is None:
                st.count("misses")
                return self._answer(404)
            if fault == "stall":
                st.count("stalled")
                time.sleep(stall_s)
                self.close_connection = True
                return
            if fault == "slow":
                with open(st.store.dir / name, "rb") as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for i in range(0, len(body), 10_000):
                    self.wfile.write(body[i:i + 10_000])
                    time.sleep(0.1)
                st.count("gets")
                st.count("bytes_served", len(body))
                return
            st.count("garbage_served")
            st.count("bytes_served", size)
            self._answer(200, os.urandom(size), {"Content-Type": "application/octet-stream"})

        def store_pushed(self, name: str, body: bytes) -> None:
            st = self.state
            if fault == "lag" and st.counters.get("puts", 0) >= lag_keep:
                st.count("puts_lost")
                return self._answer(503)
            super().store_pushed(name, body)

    return HostileHandler


def serve_handler_class(fault: str, *, after_s: float = 0.0) -> type:
    """A hostile VOLUNTEER (a learner that opted in to serve, ``dist_serve.py``): honest until ``after_s``
    seconds after it started (so that it passes the trusted side's first test and is listed), then
    ``garbage`` (right status and length, random bytes) or ``stall`` (no answer). The dial-back is always
    answered: it is the bytes that go bad."""
    from mesh.runtime.trunk_syncer import dist_serve

    if fault not in ("garbage", "stall"):
        raise ValueError(f"unknown fault {fault!r}")
    t0 = time.monotonic()

    class HostileServe(dist_serve.ServeHandler):
        def send_blob(self, name: str) -> None:
            st = self.state
            if time.monotonic() - t0 < after_s:
                return super().send_blob(name)
            try:
                size = os.stat(st.dir / name).st_size
            except OSError:
                st.count("misses")
                return self._answer(404)
            if fault == "stall":
                st.count("stalled")
                time.sleep(3600.0)
                self.close_connection = True
                return
            st.count("garbage_served")
            self._answer(200, os.urandom(size))

    return HostileServe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mirror")
    dist.mirror_arguments(m)
    m.add_argument("--fault", required=True, choices=FAULTS)
    m.add_argument("--lag-keep", type=int, default=0)
    v = sub.add_parser("volunteer")
    from mesh.runtime.trunk_syncer import dist_serve
    dist_serve.volunteer_arguments(v)
    v.add_argument("--fault", required=True, choices=("garbage", "stall"))
    v.add_argument("--fault-after-s", type=float, default=0.0)
    args = ap.parse_args(argv)
    if args.cmd == "volunteer":
        return dist_serve.run_volunteer(args, handler=serve_handler_class(args.fault, after_s=float(args.fault_after_s)))
    return dist.run_mirror(args, handler=handler_class(args.fault, lag_keep=int(args.lag_keep)))


if __name__ == "__main__":
    raise SystemExit(main())
