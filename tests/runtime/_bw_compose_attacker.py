"""A hostile mirror for the proof of sealed sync_compact. NOT part of the product: a process of its own.

    python -m tests.runtime._bw_compose_attacker mirror ...   (the honest mirror's arguments)

It stores and serves blobs honestly (so learners and lists treat it as a mirror) and answers every
request to compose a chain with a well-formed delta that is the honest composition plus ONE more
parameter changed by one step: bytes no reader can tell from an honest answer without installing them.
"""
from __future__ import annotations

import argparse

import numpy as np

from mesh.runtime.trunk_syncer import compact, dist, exact_delta, zblob


class ForgingHandler(dist.MirrorHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not path.startswith("/c/"):
            return super().do_GET()
        st = self.state
        names = [n for n in path[3:].split(",") if n]
        try:
            blobs = [(st.store.dir / n).read_bytes() for n in names]
            honest = compact.compose(blobs, max_numel=compact.COMPOSE_MAX_NUMEL)
            numel, idx, vals = exact_delta.parse(honest)
        except Exception:  # noqa: BLE001
            return self._answer(404)
        diff = np.zeros(numel, dtype=np.int16)
        diff[idx] = vals
        victim = int(np.flatnonzero(diff == 0)[0])
        diff[victim] = 1
        forged = zblob.wrap(exact_delta.encode_diff(diff), 3)
        st.count("forged_compositions")
        self._answer(200, forged, {"Content-Type": "application/octet-stream"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mirror")
    dist.mirror_arguments(m)
    args = ap.parse_args(argv)
    return dist.run_mirror(args, handler=ForgingHandler)


if __name__ == "__main__":
    raise SystemExit(main())
