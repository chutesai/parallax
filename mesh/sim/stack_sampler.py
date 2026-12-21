"""Diagnosis only, simulator only: run another program in this interpreter and, when a trigger file appears,
write the stacks of ALL its threads a number of times.

The interpreter's own fatal dump stops at 100 threads and ends the process; a relay has more threads than that
and the one worth seeing (its grant worker) is among the oldest. This takes samples and lets the process go on.

usage: python -m mesh.sim.stack_sampler <out file> <count> <interval s> -- <the program's own arguments>
The samples start when ``<out file>.go`` exists; ``<out file>.done`` is written after the last one.
"""
from __future__ import annotations

import os
import runpy
import sys
import threading
import time


def _sample(out: str, count: int, interval_s: float) -> None:
    go = out + ".go"
    while not os.path.exists(go):
        time.sleep(0.25)
    me = threading.get_ident()
    with open(out, "a", encoding="utf-8") as fh:
        for i in range(count):
            frames = sys._current_frames()
            names = {t.ident: t.name for t in threading.enumerate()}
            fh.write(f"=== sample {i} unix={time.time():.3f} threads={len(frames)}\n")
            for ident, frame in frames.items():
                if ident == me:
                    continue
                fh.write(f"--- thread {names.get(ident, '?')}\n")
                depth = 0
                while frame is not None and depth < 40:
                    code = frame.f_code
                    fh.write(f"{code.co_filename}:{frame.f_lineno} {code.co_name}\n")
                    frame = frame.f_back
                    depth += 1
            fh.flush()
            time.sleep(interval_s)
    with open(out + ".done", "w", encoding="utf-8") as fh:
        fh.write("done\n")


def main(argv: list[str]) -> None:
    cut = argv.index("--")
    out, count, interval_s = argv[0], int(argv[1]), float(argv[2])
    rest = [a for a in argv[cut + 1:]]
    while rest and rest[0] in ("-u", "-B"):
        rest.pop(0)
    threading.Thread(target=_sample, args=(out, count, interval_s), name="stack-sampler", daemon=True).start()
    if rest[0] == "-m":
        sys.argv = [rest[1], *rest[2:]]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = list(rest)
        sys.path.insert(0, os.path.dirname(os.path.abspath(rest[0])))
        runpy.run_path(rest[0], run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
