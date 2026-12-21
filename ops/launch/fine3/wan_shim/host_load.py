#!/usr/bin/env python3
"""Simulator fixture: processor and memory traffic standing in for work the simulator's own trusted
processes do not do at launch shape (a trunk home's merge and publish, an expert owner slot's fold).

The simulator's homes and owners handle synthetic fragments of a few kilobytes; at launch shape a home
merges offers of a 47 million value fragment and an owner slot folds 29 million value experts. To see
whether that work starves a relay on the same host, this program keeps ``--threads`` processes busy adding
arrays of ``--values`` float32 values (memory traffic as a merge has, not a spin loop), ``--on-s`` seconds
out of every ``--on-s + --off-s``. It writes how many passes each process completed per second, so a load
that was itself starved shows. It does nothing else: no network, no key, no file but its status.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import time


def _work(idx: int, values: int, on_s: float, off_s: float, counter) -> None:
    import numpy as np

    a = np.ones(values, dtype=np.float32)
    b = np.full(values, 1e-6, dtype=np.float32)
    t0 = time.monotonic()
    while True:
        phase = (time.monotonic() - t0) % (on_s + off_s) if off_s > 0 else 0.0
        if phase < on_s:
            np.add(a, b, out=a)
            with counter.get_lock():
                counter.value += 1
        else:
            time.sleep(min(0.2, on_s + off_s - phase))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--values", type=int, default=47_000_000)
    ap.add_argument("--on-s", type=float, default=1.0)
    ap.add_argument("--off-s", type=float, default=0.0)
    ap.add_argument("--status", default="")
    args = ap.parse_args(argv)
    stop = {"stop": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("stop", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("stop", True))
    counters = [mp.Value("q", 0) for _ in range(args.threads)]
    procs = [mp.Process(target=_work, args=(i, args.values, args.on_s, args.off_s, counters[i]), daemon=True)
             for i in range(args.threads)]
    for p in procs:
        p.start()
    print(f"[host-load] {args.threads} processes of {args.values} float32 values, {args.on_s} s on, {args.off_s} s off", flush=True)
    series = []
    t0, prev = time.monotonic(), [0] * args.threads
    try:
        while not stop["stop"]:
            time.sleep(10.0)
            now = [c.value for c in counters]
            series.append([round(time.monotonic() - t0, 1), sum(now) - sum(prev)])
            prev = now
            if args.status:
                tmp = args.status + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"threads": args.threads, "values": args.values, "on_s": args.on_s, "off_s": args.off_s,
                               "passes_total": sum(now), "passes_per_10_s": series}, fh)
                os.replace(tmp, args.status)
    finally:
        for p in procs:
            p.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
