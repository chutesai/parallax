"""The trusted reference learner: answers the trunk homes' requests.

    python -m mesh.guards.reference_worker --spool-root <dir> --backend synthetic \
        --genesis-dir <trunk genesis dir> --seed <run seed> [--status-out <file>] [--once]

`--spool-root` holds one spool per trunk home (`<root>/<home>/req|res|done`, see
`mesh.guards.reference_queue`); a directory that is itself a spool is served too.

Request kinds

``recompute_window`` (layer 4): recompute the update of one granted block window on one base
    version of one fragment and class, with the SAME learner code a learner runs. The result is
    the encoded update lane; the home compares it with what the learners sent.
``loss_probe`` (layer 3): evaluate the held-out objective for a round's merged update and, on a
    regression, for subsets of its contributors (bisection). See `mesh.guards.loss_probe_service`.

Backends

``synthetic``  the simulator's learner (`mesh.participant.backends.synthetic`): no model. Used by
    every test and simulator proof.
``spark`` / ``mlx``  a real GPU learner. NOT IMPLEMENTED here: the command a deployment runs is

        python -m mesh.guards.reference_worker --spool-root <dir shared with the homes> \
            --backend spark --node-volume <volume of an admitted reference identity>

    and it needs, from the learner lanes: (1) a way to load the fragment states of a named base
    version (the learner only keeps the current one; the relays keep absolute checkpoints every
    few versions plus the update blobs between them), (2) a way to feed exactly the blocks of a
    grant interval through the training step outside the live data loop, (3) the trunk learner's
    encode of that window for one fragment. Until those exist this worker refuses such requests
    with ``backend_not_implemented`` and the home leaves the check open (nobody is struck).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping

REFERENCE_NODE_ID = 4_000_000_001  # names the reference machine inside the encoded lane only


class SyntheticBackend:
    """The simulator's learner code, run on the trusted side."""

    name = "synthetic"

    def __init__(self, *, genesis_dir: str, seed: int) -> None:
        from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis

        self.layouts, _digests, _ = load_layouts_from_genesis(Path(genesis_dir))
        self.seed = int(seed)
        self.eval_noise = 0.0

    def recompute_window(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], bytes]:
        from mesh.guards.grant_citation import window_content_key
        from mesh.participant.backends.synthetic.payloads import build_trunk_offer

        fid, cls, base_version = int(body["fragment_id"]), str(body["cls"]), int(body["base_version"])
        lay = self.layouts[fid]
        built = build_trunk_offer(
            seed=self.seed, participant_id="reference", node_id=REFERENCE_NODE_ID, incarnation=1, step=0, layout=lay,
            run_epoch=int(body.get("run_epoch", 0)), term=int(body.get("term", 1)), version=base_version,
            base_digest=str(body.get("base_digest", "")), steps_in_window=max(1, int(body.get("c_steps", 1))),
            tokens_in_window=max(1, int(body.get("c_tokens", 1))), density=float(body.get("density") or 0.125),
            debt_density_ratio=0.0, content_key=window_content_key(body["interval"], base_version),
            **({"objective_bias": float(body["objective_bias"])} if body.get("objective_bias") else {}),
        )
        lane = next(ln for ln in built.envelope.lanes if ln.cls == cls)
        return (
            {"ok": True, "node_id": REFERENCE_NODE_ID, "fresh_cid": lane.fresh_cid, "g_norm": float(lane.g_norm), "backend": self.name},
            built.packets[(cls, "fresh")],
        )

    def loss_probe(self, body: Mapping[str, Any], payload: bytes | None) -> dict[str, Any]:
        from mesh.guards.loss_probe_service import synthetic_probe_answer

        return synthetic_probe_answer(body, payload, seed=self.seed, eval_noise=self.eval_noise)


class NotImplementedBackend:
    def __init__(self, name: str) -> None:
        self.name = name

    def recompute_window(self, body):  # noqa: ANN001
        return {"ok": False, "error": "backend_not_implemented", "backend": self.name}, None

    def loss_probe(self, body, payload):  # noqa: ANN001
        return {"ok": False, "error": "backend_not_implemented", "backend": self.name}


def _spools(root: Path):
    from mesh.guards.reference_queue import ReferenceSpool

    if (root / "req").is_dir():
        yield ReferenceSpool(root)
    for child in sorted(p for p in root.iterdir() if p.is_dir() and (p / "req").is_dir()):
        yield ReferenceSpool(child)


def serve_once(root: Path, backend: Any, stats: dict[str, Any]) -> int:
    done = 0
    for spool in _spools(root):
        for req in spool.pending():
            kind, rid, body = str(req.get("kind")), str(req.get("id")), req.get("body") or {}
            t0 = time.perf_counter()
            c0 = time.process_time()
            payload = None
            try:
                if kind == "recompute_window":
                    result, payload = backend.recompute_window(body)
                elif kind == "loss_probe":
                    result = backend.loss_probe(body, spool.request_payload(rid))
                else:
                    result = {"ok": False, "error": f"unknown request kind {kind}"}
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            dt = time.perf_counter() - t0
            result = dict(result, kind=kind, seconds=round(dt, 6), cpu_seconds=round(time.process_time() - c0, 6),
                          queue_wait_s=round(max(0.0, time.time() - float(req.get("submitted_unix_ms", 0)) / 1000.0 - dt), 3))
            spool.answer(rid, result, payload=payload)
            k = stats.setdefault(kind, {"count": 0, "failed": 0, "seconds": 0.0, "cpu_seconds": 0.0, "max_seconds": 0.0, "queue_wait_s": 0.0})
            k["count"] += 1
            k["failed"] += int(not result.get("ok"))
            k["seconds"] += dt
            k["cpu_seconds"] += float(result["cpu_seconds"])
            k["max_seconds"] = max(k["max_seconds"], dt)
            k["queue_wait_s"] += float(result["queue_wait_s"])
            done += 1
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spool-root", required=True)
    ap.add_argument("--backend", default="synthetic", choices=("synthetic", "spark", "mlx"))
    ap.add_argument("--genesis-dir", default="")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--synthetic-eval-noise", type=float, default=0.02,
                    help="synthetic backend: standard deviation of the noise of one held-out evaluation, in gain units")
    ap.add_argument("--status-out", default="")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.spool_root)
    root.mkdir(parents=True, exist_ok=True)
    backend = SyntheticBackend(genesis_dir=args.genesis_dir, seed=args.seed) if args.backend == "synthetic" else NotImplementedBackend(args.backend)
    if args.backend == "synthetic":
        backend.eval_noise = float(args.synthetic_eval_noise)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    stats: dict[str, Any] = {}
    started = time.time()
    last_status = 0.0
    while not stop.is_set():
        n = serve_once(root, backend, stats)
        now = time.time()
        if args.status_out and (n or now - last_status > 5.0):
            doc = {"backend": backend.name, "pid": os.getpid(), "started_unix": started, "now_unix": now, "kinds": stats}
            tmp = Path(args.status_out).with_suffix(".tmp")
            tmp.write_text(json.dumps(doc, sort_keys=True))
            os.replace(tmp, args.status_out)
            last_status = now
        if args.once:
            break
        if not n:
            stop.wait(max(0.02, float(args.poll_s)))
    if args.status_out:
        Path(args.status_out).write_text(json.dumps({"backend": backend.name, "pid": os.getpid(), "started_unix": started, "now_unix": time.time(), "kinds": stats}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
